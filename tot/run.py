# -*- coding: utf-8 -*-
# tot/run.py —— 只使用预构建索引 (flatip.index + meta.pkl)
import os
import sys
import subprocess
import time  # ← TIMER

# 仅当外部未设置时，给个稳妥默认；别强行覆盖
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:256,garbage_collection_threshold:0.8",
)

# === 默认开启：题目级自适应清理 ===
# auto：仅当碎片 > 6GB 或 碎片率 > 40% 时清理
os.environ.setdefault("TOT_CUDA_GC", "auto")

# === 32k 滑窗软截断的默认环境参数（可被外部覆盖） ===
os.environ.setdefault("TOT_CLIP_PROMPT_TOKENS", "32768")  # 总上下文预算
os.environ.setdefault("TOT_CLIP_HEAD", "2048")            # 前缀保留
# os.environ.setdefault("TOT_GEN_GUARD_TOKENS", "1024")   # 若需固定可开启

import json
import re
from typing import Tuple, Dict, Any, List, Optional
import random
import argparse
import logging
import jsonlines
from tqdm import tqdm
from openai import BadRequestError, APIStatusError as HTTPStatusError
import importlib.util

from evaluator import gpt4_semantic_score, rouge_l_f1
from tot.prompts.graph_prompts import graph_agent_prompt, graph_agent_prompt_zeroshot
from tot.agent.GraphAgent import GraphAgent
from tot.planner.sql2linear_pipeline import compile_query

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


class ListHandler(logging.Handler):
    def __init__(self, target_list):
        super().__init__(level=logging.DEBUG)
        self.target_list = target_list
        self.setFormatter(logging.Formatter("%(asctime)s  [planner]  %(message)s"))

    def emit(self, record):
        try:
            self.target_list.append(self.format(record))
        except Exception:
            self.handleError(record)


def _trace_single_chain(root_node):
    chain = []
    cur = root_node
    while cur:
        chain.append(cur)
        if not cur.children:
            break
        next_ok = None
        for ch in cur.children:
            if not ch.failed:
                next_ok = ch
                break
        if not next_ok:
            break
        cur = next_ok
    return chain


# NEW: 本地简易 dlog（与 planner 里的 _dlog 一致语义）
def _dlog(agent, text: str) -> None:
    try:
        agent.debug_log.append(text)
    except Exception:
        pass


def _exec_cwq_sparql_for_gold(sparql: str, endpoint_url: str) -> List[str]:
    """把 CWQ 样本里的 SPARQL 发到 Virtuoso SPARQL 端点，拿回文本答案列表。"""
    if not sparql or not endpoint_url:
        return []
    try:
        try:
            import requests

            resp = requests.post(
                endpoint_url,
                headers={"Accept": "application/sparql-results+json"},
                data={"query": sparql},
                timeout=60,
            )
            resp.raise_for_status()
            js = resp.json()
        except Exception:
            import urllib.parse, urllib.request, json as _json

            req = urllib.request.Request(
                endpoint_url,
                data=urllib.parse.urlencode({"query": sparql}).encode("utf-8"),
                headers={"Accept": "application/sparql-results+json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as f:
                js = _json.loads(f.read().decode("utf-8", "ignore"))

        head_vars = (js.get("head") or {}).get("vars") or []
        bindings = (js.get("results") or {}).get("bindings", [])
        prefer = "x" if "x" in head_vars else None

        out = []
        for b in bindings:
            if prefer and prefer in b:
                keys = [prefer]
            else:
                keys = head_vars or list(b.keys())
            for v in keys:
                if not v:
                    continue
                cell = b.get(v)
                if not cell:
                    continue
                val = cell.get("value", "")
                if val:
                    out.append(str(val))
        seen = set()
        uniq = []
        for s in out:
            key = " ".join(str(s).lower().split())
            if key not in seen:
                seen.add(key)
                uniq.append(s)
        return uniq
    except Exception as e:
        logging.warning("CWQ gold from SPARQL failed: %s", e)
        return []


def _build_sql_linear_bundle(
    sparql: str,
    *,
    question: str = "",
    qid: str = "",
) -> Tuple[Dict[str, Any], Any]:
    """
    Compile SPARQL into linear plan structures via sql2linear_pipeline.
    Returns (bundle, pipeline_output) so caller can log extra details.
    """
    pipeline_output = compile_query(sparql=sparql)
    bundle = {
        "linear": list(pipeline_output.stage_linear_steps or []),
        "resolved_entities": {},
        "plan_text": pipeline_output.plan_text,
        "native_plan_text": pipeline_output.L2_native_plan_text,
        "gated_reasons": list(pipeline_output.gated_reasons or []),
        "answer_agg": pipeline_output.answer_agg,
        "answer_agg_var": pipeline_output.answer_agg_var,
    }
    return bundle, pipeline_output


def _inject_sql_linear_boot_log(
    *,
    agent,
    qid: str,
    question: str,
    bundle: Dict[str, Any],
    pipeline_output: Any,
) -> None:
    """Append sql2linear plan snapshot into agent.debug_log."""
    summary_lines = [
        "=== [BOOT/INJECT] Planner Snapshot (SQL2Linear) ===",
        f"[INJECT] qid={qid}",
        f"[INJECT] question={question}",
        f"[INJECT] plan_linear.len={len(bundle.get('linear') or [])}",
    ]
    reasons = bundle.get("gated_reasons") or []
    if reasons:
        summary_lines.append(f"[INJECT] gated_reasons={reasons}")
    ans_agg = bundle.get("answer_agg")
    if ans_agg:
        summary_lines.append(
            f"[INJECT] answer_agg={ans_agg} var={bundle.get('answer_agg_var')}"
        )
    for line in summary_lines:
        _dlog(agent, line)

    native_text = (getattr(pipeline_output, "L2_native_plan_text", "") or "").strip()
    if native_text:
        _dlog(agent, "[INJECT] native_plan:\n" + native_text)
    visible_text = (getattr(pipeline_output, "plan_text", "") or "").strip()
    if visible_text:
        _dlog(agent, "[INJECT] visible_plan:\n" + visible_text + ("\n" if not visible_text.endswith("\n") else ""))

# === 增量/恢复：读取已存在的 jsonl 结果 ===
def _load_existing(save_path: str) -> Tuple[set, Dict[str, Any]]:
    done_qids = set()
    records: Dict[str, Any] = {}
    try:
        if os.path.isfile(save_path):
            with jsonlines.open(save_path, "r") as r:
                for obj in r:
                    qid = obj.get("qid")
                    if qid is not None:
                        done_qids.add(qid)
                        records[qid] = obj
    except Exception as e:
        logging.warning("Resume: failed to read existing results from %s: %s", save_path, e)
    return done_qids, records

# === 增量/恢复：原子 upsert（以 qid 去重） ===
def _upsert_jsonl_atomic(save_path: str, new_obj: Dict[str, Any]) -> None:
    existing: Dict[str, Any] = {}
    try:
        if os.path.isfile(save_path):
            with jsonlines.open(save_path, "r") as r:
                for obj in r:
                    qid = obj.get("qid")
                    if qid is not None:
                        existing[qid] = obj
    except Exception as e:
        logging.warning("Upsert: failed to read existing %s: %s (will recreate)", save_path, e)
    existing[new_obj.get("qid")] = new_obj
    tmp_path = save_path + ".tmp"
    with jsonlines.open(tmp_path, "w") as w:
        for obj in existing.values():
            w.write(obj)
    os.replace(tmp_path, save_path)


def _load_qa_pairs(args) -> List[Dict[str, Any]]:
    qa_file = args.qa_file or os.path.join(args.path, "data.json")
    if not os.path.isfile(qa_file):
        raise FileNotFoundError(f"QA file not found: {qa_file}")

    def _is_graphquestions_list(obj):
        """GraphQuestions format: a JSON list of dicts with keys like qid/question/answer/sparql_query."""
        return (
            isinstance(obj, list)
            and obj
            and isinstance(obj[0], dict)
            and "qid" in obj[0]
            and "question" in obj[0]
            and ("sparql_query" in obj[0] or "s_expression" in obj[0])
            and ("answer" in obj[0] or "answers" in obj[0])
        )

    def _is_cwq_array(obj):
        return (
            isinstance(obj, list)
            and obj
            and isinstance(obj[0], dict)
            and "question" in obj[0]
            and ("ID" in obj[0] or "qid" in obj[0])
        )

    def _is_webqsp_root(obj):
        """WebQSP original format: {"Questions":[{"QuestionId","RawQuestion","Parses":[{"Sparql","Answers":...}, ...]}, ...]}"""
        if not isinstance(obj, dict):
            return False
        qs = obj.get("Questions")
        if not (isinstance(qs, list) and qs and isinstance(qs[0], dict)):
            return False
        return ("QuestionId" in qs[0]) and ("RawQuestion" in qs[0] or "ProcessedQuestion" in qs[0])

    def _is_webqsp_list(obj):
        """Some local dumps store WebQSP as a JSON list of question dicts."""
        if not (isinstance(obj, list) and obj and isinstance(obj[0], dict)):
            return False
        return ("QuestionId" in obj[0]) and ("RawQuestion" in obj[0] or "ProcessedQuestion" in obj[0])

    def _normalize_answers(ans):
        if not ans:
            return []
        if isinstance(ans, list):
            if ans and isinstance(ans[0], dict):
                out = []
                seen = set()
                for a in ans:
                    if not isinstance(a, dict):
                        v = str(a).strip()
                    else:
                        v = (
                            a.get("answer")
                            or a.get("value")
                            or a.get("text")
                            or a.get("EntityName")
                            or a.get("AnswerArgument")
                            or a.get("entity_name")
                            or a.get("answer_argument")
                            or ""
                        )
                        v = str(v).strip()
                    if not v:
                        continue
                    key = " ".join(v.lower().split())
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(v)
                return out
            return [str(x).strip() for x in ans if str(x).strip()]
        return [str(ans).strip()]

    def _pick_webqsp_sparql(parses: List[Dict[str, Any]]) -> str:
        for p in parses or []:
            if not isinstance(p, dict):
                continue
            s = p.get("Sparql") or p.get("sparql") or p.get("SPARQL") or ""
            s = str(s).strip()
            if s:
                return s
        return ""

    def _preprocess_graphquestions_sparql(sparql: str) -> str:
        """
        GraphQuestions SPARQL often uses:
          - PREFIX : <http://rdf.freebase.com/ns/>
          - VALUES ?xN { :m.xxx } anchors

        Our sql2linear pipeline recognizes ns:m.xxx constants better than VALUES-bound vars.
        So we:
          1) Rewrite ':' FB namespace prefix to 'ns:' (only when preceded by whitespace)
          2) Inline single-MID VALUES bindings by substituting the var with ns:m.xxx and removing the VALUES line
        """
        if not sparql:
            return ""
        s = str(sparql)
        # Normalize Freebase namespace prefix name.
        s = re.sub(
            r"PREFIX\s+:\s*<http://rdf\.freebase\.com/ns/>",
            "PREFIX ns: <http://rdf.freebase.com/ns/>",
            s,
            flags=re.I,
        )
        # Replace occurrences like " :m.abc" / " :type.object.type" with " ns:m.abc" / " ns:type.object.type".
        s = re.sub(r"(\s):([A-Za-z0-9_.\\-]+)", r"\\1ns:\\2", s)

        # Extract single-MID VALUES bindings.
        vals: Dict[str, str] = {}
        for m in re.finditer(
            r"VALUES\s+(\?\w+)\s*\{\s*ns:(m\.[0-9A-Za-z_\\-]+)\s*\}",
            s,
            flags=re.I,
        ):
            vals[m.group(1)] = f"ns:{m.group(2)}"

        if not vals:
            return s

        # Drop VALUES lines (they are now inlined as constants).
        s = re.sub(
            r"^\s*VALUES\s+\?\w+\s*\{\s*ns:m\.[0-9A-Za-z_\\-]+\s*\}\s*$",
            "",
            s,
            flags=re.I | re.M,
        )
        # Substitute vars with constants (token-aware).
        for var, const in vals.items():
            s = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(var)}(?![A-Za-z0-9_])",
                const,
                s,
            )
        return s

    qa_pairs: List[Dict[str, Any]] = []
    try:
        with open(qa_file, "r", encoding="utf-8") as f:
            raw = json.load(f)
            if _is_graphquestions_list(raw):
                for i, o in enumerate(raw):
                    if not isinstance(o, dict):
                        continue
                    qid = o.get("qid") or o.get("ID") or f"graphquestions_{i}"
                    question = (o.get("question") or "").strip()
                    ans_raw = o.get("answer") or o.get("answers")
                    sparql_raw = o.get("sparql_query") or o.get("sparql") or o.get("SPARQL") or ""
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            "sparql": _preprocess_graphquestions_sparql(sparql_raw),
                        }
                    )
            elif _is_cwq_array(raw):
                for i, o in enumerate(raw):
                    qid = o.get("ID") or o.get("qid") or f"cwq_{i}"
                    question = (o.get("question") or "").strip()
                    ans_raw = o.get("answers")
                    if (
                        (not ans_raw)
                        and args.cwq_eval_from_sparql
                        and o.get("sparql")
                        and args.kg_backend == "freebase_sparql"
                    ):
                        if not args.freebase_sparql_url:
                            logging.warning(
                                "No --freebase_sparql_url; skip SPARQL gold for qid=%s",
                                qid,
                            )
                            ans_raw = []
                        else:
                            ans_raw = _exec_cwq_sparql_for_gold(
                                o["sparql"], args.freebase_sparql_url
                            )
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            "sparql": o.get("sparql"),
                        }
                    )
            elif _is_webqsp_root(raw):
                for i, q in enumerate(raw.get("Questions") or []):
                    if not isinstance(q, dict):
                        continue
                    qid = q.get("QuestionId") or q.get("qid") or f"webqsp_{i}"
                    question = (q.get("RawQuestion") or q.get("ProcessedQuestion") or "").strip()
                    parses = q.get("Parses") or []
                    ans_raw = []
                    for p in parses:
                        if isinstance(p, dict):
                            ans_raw.extend(p.get("Answers") or [])
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            "sparql": _pick_webqsp_sparql(parses),
                        }
                    )
            elif _is_webqsp_list(raw):
                for i, q in enumerate(raw):
                    if not isinstance(q, dict):
                        continue
                    qid = q.get("QuestionId") or q.get("qid") or f"webqsp_{i}"
                    question = (q.get("RawQuestion") or q.get("ProcessedQuestion") or "").strip()
                    parses = q.get("Parses") or []
                    ans_raw = []
                    for p in parses:
                        if isinstance(p, dict):
                            ans_raw.extend(p.get("Answers") or [])
                    qa_pairs.append(
                        {
                            "qid": qid,
                            "question": question,
                            "answer": _normalize_answers(ans_raw),
                            "sparql": _pick_webqsp_sparql(parses),
                        }
                    )
            else:
                with jsonlines.open(qa_file, "r") as r:
                    for obj in r:
                        qa_pairs.append(obj)
    except json.JSONDecodeError:
        with jsonlines.open(qa_file, "r") as r:
            for obj in r:
                qa_pairs.append(obj)
    # 可选：固定种子随机抽样，便于快速子集评估
    sample_size = getattr(args, "sample_size", None)
    if sample_size and sample_size > 0 and len(qa_pairs) > sample_size:
        total = len(qa_pairs)
        seed = getattr(args, "sample_seed", 42)
        rng = random.Random(seed)
        qa_pairs = rng.sample(qa_pairs, sample_size)
        logging.info("Sampled %d QA pairs (seed=%s) from total %d", sample_size, seed, total)
    return qa_pairs


def _split_qa_pairs(qa_pairs: List[Dict[str, Any]], total_shards: int) -> List[List[Dict[str, Any]]]:
    if total_shards <= 1:
        return [qa_pairs]
    shards: List[List[Dict[str, Any]]] = []
    n = len(qa_pairs)
    base = n // total_shards
    remainder = n % total_shards
    start = 0
    for shard_id in range(total_shards):
        extra = 1 if shard_id < remainder else 0
        end = start + base + extra
        shards.append(qa_pairs[start:end])
        start = end
    return shards


def _derive_worker_paths(base_save_file: str, shard_id: int, total_shards: int) -> Tuple[str, str]:
    base_dir = os.path.dirname(base_save_file) or "."
    if total_shards <= 1:
        return base_save_file, os.path.join(base_dir, "logs")

    base_name = os.path.basename(base_save_file)
    root, ext = os.path.splitext(base_name)
    if not ext:
        ext = ".jsonl"
    save_file = os.path.join(base_dir, f"{root}.shard{shard_id}{ext}")
    log_dir = os.path.join(base_dir, f"logs_shard_{shard_id}")
    return save_file, log_dir


def _merge_shard_outputs(base_save_file: str, shard_files: List[str]) -> None:
    merged: Dict[str, Dict[str, Any]] = {}
    for path in shard_files:
        if not os.path.isfile(path):
            continue
        try:
            with jsonlines.open(path, "r") as reader:
                for obj in reader:
                    qid = obj.get("qid")
                    if qid is not None:
                        merged[qid] = obj
        except Exception as exc:
            logging.warning("Skip merging shard %s due to error: %s", path, exc)
    if not merged:
        logging.info("No shard outputs merged; result file unchanged.")
        return
    tmp_path = base_save_file + ".merged"
    with jsonlines.open(tmp_path, "w") as writer:
        for obj in merged.values():
            writer.write(obj)
    os.replace(tmp_path, base_save_file)


def _maybe_download_cwq_files(args) -> None:
    dataset = (args.dataset or "").strip().upper()
    if dataset != "CWQ":
        return
    if args.kg_backend != "freebase_sparql":
        return
    if getattr(args, "skip_cwq_download", False):
        return
    target_dir = args.path
    if not target_dir:
        return
    os.makedirs(target_dir, exist_ok=True)
    repo = args.cwq_data_repo or os.getenv("TOT_CWQ_DATA_REPO") or "YF0808/CWQ"
    filenames = [
        "ComplexWebQuestions_train.json",
        "ComplexWebQuestions_dev.json",
        "ComplexWebQuestions_test.json",
    ]
    missing = [
        fname for fname in filenames if not os.path.isfile(os.path.join(target_dir, fname))
    ]
    if not missing:
        return
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:  # pragma: no cover - optional dep
        logging.warning("CWQ auto-download skipped (huggingface_hub missing): %s", exc)
        return
    token = (
        args.cwq_data_token
        or os.getenv("TOT_CWQ_DATA_TOKEN")
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    )
    for fname in missing:
        try:
            hf_hub_download(
                repo_id=repo,
                filename=fname,
                repo_type="dataset",
                local_dir=target_dir,
                local_dir_use_symlinks=False,
                token=token,
            )
            logging.info("[CWQ] Downloaded %s from %s", fname, repo)
        except Exception as exc:
            logging.warning("[CWQ] Failed to download %s from %s: %s", fname, repo, exc)


def main():
    ap = argparse.ArgumentParser("Run Single-line TOT with Reflection (GraphAgent)")
    ap.add_argument("--dataset", "--data", dest="dataset", default="biomedical",
                    help="数据集名（对应 tot/data/<dataset>）")
    ap.add_argument("--path", default=None,
                    help="数据集目录（含 graph.json 与 data.json）; 默认 tot/data/<dataset>")
    ap.add_argument("--qa_file", default=None,
                    help="QA 文件路径。支持 jsonlines(一行一个对象) 或 CWQ 的 JSON 数组。")
    ap.add_argument("--sample_size", type=int, default=None,
                    help="可选：固定种子随机抽样 N 条 QA 运行（默认全量）")
    ap.add_argument("--sample_seed", type=int, default=42,
                    help="随机抽样的种子（配合 --sample_size）")
    ap.add_argument("--cwq_eval_from_sparql", action="store_true",
                    help="当样本没有 answers 字段时，用样本的 sparql 到 Freebase 端点查询得到 gold。")
    ap.add_argument("--cwq-data-repo",
                    default=os.getenv("TOT_CWQ_DATA_REPO"),
                    help="CWQ 数据（train/dev/test）所在的 HuggingFace dataset repo，默认 YF0808/CWQ。")
    ap.add_argument("--cwq-data-token",
                    default=os.getenv("TOT_CWQ_DATA_TOKEN"),
                    help="可选：下载 CWQ 数据时使用的 HuggingFace token。")
    ap.add_argument("--skip-cwq-download", action="store_true",
                    help="禁用 CWQ 数据文件的自动下载。")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--openai_api_key", help="OpenAI API Key")
    group.add_argument("--model_path",    help="本地 HF 模型路径")

    ap.add_argument("--llm_backend", choices=["openai","hf_local","hf_chat"], default="openai")
    ap.add_argument("--llm_version", default="gpt-3.5-turbo")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_steps", type=int, default=10)
    ap.add_argument("--reason-max", type=int, default=50)
    ap.add_argument("--json-max", type=int, default=70)
    ap.add_argument("--refl-char-budget", type=int, default=None)
    # 修复 action 写法，允许通过环境变量控制默认值
    ap.add_argument("--zero_shot", action="store_true",
                    default=(os.getenv("TOT_ZERO_SHOT", "0") == "1"))
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--save_file", required=True)

    ap.add_argument("--kg_backend", default="json", choices=["json", "freebase_sparql"],
                    help="知识库后端：json(默认) 或 freebase_sparql")
    ap.add_argument("--schema_mode", default=None, choices=["strict", "light"],
                    help="覆盖默认校验模式：json=strict, freebase_sparql=light")
    ap.add_argument("--freebase_sparql_url", default=None,
                    help="Freebase SPARQL HTTP 端点（可选，ODBC 失败时兜底）")
    ap.add_argument("--freebase_odbc_dsn", default=None,
                    help="可选：ODBC DSN 名称；缺省使用 Virtuoso 驱动直连")
    ap.add_argument("--freebase_odbc_host", default=None,
                    help="ODBC 直连主机，默认 localhost")
    ap.add_argument("--freebase_odbc_port", default=None,
                    help="ODBC 直连端口，默认 1111")
    ap.add_argument("--freebase_alias", default=None,
                    help="可选：名称→MID 别名表，制表符分隔")

    # === 只读索引相关（仅 json 后端需要） ===
    ap.add_argument("--index_dir", required=False,
                    help="仅 json 后端需要：目录内需有 flatip.index 与 meta.pkl，如 tot/data/<dataset>/index")
    ap.add_argument("--index_metric", choices=["ip","cosine"], default="ip",
                    help="与你合并索引时一致：ip(默认) 或 cosine")
    ap.add_argument("--embed_model_name", default="sentence-transformers/all-mpnet-base-v2",
                    help="查询向量模型")
    ap.add_argument("--faiss_gpu", action="store_true",
                    help="将索引拷到 GPU（可选）")
    ap.add_argument("--enable-relation-filter", action="store_true",
                    help="启用 RelationFilter（需预先准备关系向量）")
    ap.add_argument("--relation-embed-repo", default=None,
                    dest="relation_embedding_repo",
                    help="关系向量所在的 HuggingFace 数据集仓库（如 YF0808/CWQ）")
    ap.add_argument("--relation-embed-filename", default=None,
                    dest="relation_embedding_filename",
                    help="关系向量 NPZ 文件在仓库内的路径")
    ap.add_argument("--relation-embed-meta", default=None,
                    dest="relation_embedding_meta_filename",
                    help="可选：关系向量元数据 JSON 在仓库内的路径")
    ap.add_argument("--relation-embed-local-dir", default=None,
                    dest="relation_embedding_local_dir",
                    help="把关系向量下载/查找在该本地目录下（默认数据集目录）")
    ap.add_argument("--relation-embed-local-path", default=None,
                    dest="relation_embedding_local_path",
                    help="关系向量 NPZ 的本地完整路径（优先级最高）")
    ap.add_argument("--relation-embed-meta-local", default=None,
                    dest="relation_embedding_meta_local",
                    help="关系向量元数据 JSON 的本地完整路径")
    ap.add_argument("--relation-embed-token", default=None,
                    dest="relation_embedding_token",
                    help="可选：覆盖用于下载关系向量的 HF token（默认读环境变量）")

    # 规划器额外参数（保留）
    ap.add_argument("--no_fallback_resolve", action="store_true")
    ap.add_argument("--eval_mode", default="exact", choices=["exact","gpt4"])
    ap.add_argument("--stage_budget", type=int, default=6)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--max_combo", type=int, default=2048)
    ap.add_argument("--max_hops", type=int, default=8)
    ap.add_argument(
        "--planner",
        choices=["auto", "strong", "linear-cwq"],
        default="auto",
        help="auto: freebase+sparql 时使用轻量线性规划，否则退回强规划",
    )
    # 新增：推理时动态加载 LoRA
    ap.add_argument("--lora_dir", default=None,
                    help="LoRA 适配器目录或 HF Repo ID（仅 hf_local 时可选）")
    ap.add_argument("--peft_subfolder", default=None,
                    help="当 lora_dir 为 HF 仓库时的子目录，如 step_000030_upload")
    ap.add_argument("--peft_revision", default=None,
                    help="当 lora_dir 为 HF 仓库时的 revision（tag/branch/commit）")
    ap.add_argument("--lora_step", type=int, default=None,
                    help="语法糖：如 30 将映射为 step_000030_upload（除非显式指定 --peft_subfolder）")
    ap.add_argument("--merge_lora", action="store_true",
                    help="将 LoRA 合并进基座（仅在未 --load_in_4bit 时生效）")
    ap.add_argument("--save_merged_to", default=None,
                    help="把合并后的整模保存到该目录（可配 --exit_after_merge）")
    ap.add_argument("--exit_after_merge", action="store_true",
                    help="保存合并整模后直接退出")
    ap.add_argument("--parallel-workers", type=int, default=1,
                    help="并行 worker 数，>1 时主进程按份切数据并多进程执行")
    ap.add_argument("--parallel-index", type=int, default=None,
                    help="手动指定当前分片索引（配合 --parallel-total 使用）")
    ap.add_argument("--parallel-total", type=int, default=None,
                    help="总分片数（配合 --parallel-index 使用，手动并行时可无需 --parallel-workers）")

    args = ap.parse_args()
    if args.merge_lora and not args.lora_dir:
        logging.warning("--merge_lora 已指定，但未提供 --lora_dir；将忽略合并。")

    def _strip_parallel_tokens(tokens: List[str]) -> List[str]:
        result: List[str] = []
        skip_next = False
        for tok in tokens:
            if skip_next:
                skip_next = False
                continue
            if tok in {"--parallel-workers", "--parallel-index", "--parallel-total"}:
                skip_next = True
                continue
            if tok.startswith("--parallel-workers=") or tok.startswith(
                "--parallel-index="
            ) or tok.startswith("--parallel-total="):
                continue
            result.append(tok)
        return result

    if args.parallel_index is None and args.parallel_workers > 1:
        total = args.parallel_workers
        filtered_args = _strip_parallel_tokens(sys.argv[1:])
        processes = []
        shard_files = []
        logging.info(
            "Spawning %d workers for parallel execution (base save_file=%s)",
            total,
            args.save_file,
        )
        for shard_id in range(total):
            shard_cmd = (
                [sys.executable, "-m", "tot.run"]
                + filtered_args
                + [
                    f"--parallel-index={shard_id}",
                    f"--parallel-total={total}",
                ]
            )
            env = os.environ.copy()
            env["TOT_PARALLEL_SHARD"] = str(shard_id)
            proc = subprocess.Popen(shard_cmd, env=env)
            processes.append((proc, shard_id))
            shard_files.append(
                _derive_worker_paths(args.save_file, shard_id, total)[0]
            )
        exit_code = 0
        try:
            for proc, shard_id in processes:
                ret = proc.wait()
                if ret != 0:
                    logging.error("Shard %d exited with status %d", shard_id, ret)
                    exit_code = ret
        except KeyboardInterrupt:
            logging.warning("Received KeyboardInterrupt. Terminating workers...")
            for proc, _ in processes:
                proc.terminate()
            for proc, shard_id in processes:
                proc.wait()
            raise
        if exit_code != 0:
            sys.exit(exit_code)
        _merge_shard_outputs(args.save_file, shard_files)
        logging.info(
            "All shards completed; merged outputs into %s", args.save_file
        )
        return

    # ===== TIMER: 启动计时 =====
    t0 = time.time()
    logging.info("TIMER start")

    # 数据根
    if args.path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        args.path = os.path.join(base_dir, "data", args.dataset)

    _maybe_download_cwq_files(args)

    # LLM
    from tot.llm_factory import get_llm
    if args.llm_backend == "openai":
        os.environ["OPENAI_API_KEY"] = args.openai_api_key
        llm = get_llm("openai", api_key=args.openai_api_key, model=args.llm_version)
    elif args.llm_backend == "hf_local":
        subfolder = args.peft_subfolder
        if subfolder is None and args.lora_step is not None:
            subfolder = f"step_{args.lora_step:06d}_upload"
        llm = get_llm(
            "hf_local",
            model_path=args.model_path,
            load_in_4bit=args.load_in_4bit,
            lora_dir=args.lora_dir,
            peft_subfolder=subfolder,
            peft_revision=args.peft_revision,
            merge_lora=args.merge_lora,
            save_merged_to=args.save_merged_to,
        )
    else:
        subfolder = args.peft_subfolder
        if subfolder is None and args.lora_step is not None:
            subfolder = f"step_{args.lora_step:06d}_upload"
        llm = get_llm(
            "hf_chat",
            model_path=args.model_path,
            load_in_4bit=args.load_in_4bit,
            lora_dir=args.lora_dir,
            peft_subfolder=subfolder,
            peft_revision=args.peft_revision,
            merge_lora=args.merge_lora,
            save_merged_to=args.save_merged_to,
        )
        if args.merge_lora and args.load_in_4bit:
            raise ValueError("--merge_lora 不能与 --load_in_4bit 同时使用（4bit 无法合并）。")

    if args.exit_after_merge and args.save_merged_to:
        logging.info("Merged model saved to %s; exit as requested.", args.save_merged_to)
        return

    # 数据文件
    graph_file = os.path.join(args.path, "graph.json")
    def _exec_cwq_sparql_for_gold(sparql: str, endpoint_url: str) -> List[str]:
        """把 CWQ 样本里的 SPARQL 发到 Virtuoso SPARQL 端点，拿回文本答案列表。"""
        if not sparql or not endpoint_url:
            return []
        try:
            # 优先 requests；没有则用 urllib
            try:
                import requests
                resp = requests.post(
                    endpoint_url,
                    headers={"Accept": "application/sparql-results+json"},
                    data={"query": sparql},
                    timeout=60,
                )
                resp.raise_for_status()
                js = resp.json()
            except Exception:
                import urllib.parse, urllib.request, json as _json
                req = urllib.request.Request(
                    endpoint_url,
                    data=urllib.parse.urlencode({"query": sparql}).encode("utf-8"),
                    headers={"Accept": "application/sparql-results+json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as f:
                    js = _json.loads(f.read().decode("utf-8", "ignore"))

            head_vars = (js.get("head") or {}).get("vars") or []
            bindings = (js.get("results") or {}).get("bindings", [])
            prefer = "x" if "x" in head_vars else None

            out = []
            for b in bindings:
                if prefer and prefer in b:
                    keys = [prefer]
                else:
                    keys = head_vars or list(b.keys())
                for v in keys:
                    if not v:
                        continue
                    cell = b.get(v)
                    if not cell:
                        continue
                    val = cell.get("value", "")
                    if val:
                        out.append(str(val))
            # 去重（大小写和空白归一）
            seen = set()
            uniq = []
            for s in out:
                key = " ".join(str(s).lower().split())
                if key not in seen:
                    seen.add(key)
                    uniq.append(s)
            return uniq
        except Exception as e:
            logging.warning("CWQ gold from SPARQL failed: %s", e)
            return []

    # 选择并读取 QA 文件
    qa_pairs = _load_qa_pairs(args)
    worker_log_dir = None
    if args.parallel_index is not None:
        if args.parallel_total is None or args.parallel_total <= 0:
            raise ValueError("--parallel-total must be provided when using --parallel-index")
        total = args.parallel_total
        if not (0 <= args.parallel_index < total):
            raise ValueError(
                f"--parallel-index must be in [0, {total}); got {args.parallel_index}"
            )
        splits = _split_qa_pairs(qa_pairs, total)
        qa_pairs = splits[args.parallel_index]
        original_save = args.save_file
        args.save_file, worker_log_dir = _derive_worker_paths(
            original_save, args.parallel_index, total
        )
        logging.info(
            "Shard %d/%d assigned %d samples. Output -> %s",
            args.parallel_index,
            total,
            len(qa_pairs),
            args.save_file,
        )

    graph = None

    if args.kg_backend != "freebase_sparql":
        assert os.path.isfile(graph_file), f"缺少 {graph_file}"
        with open(graph_file, "r", encoding="utf-8") as f:
            graph = json.load(f)
    if args.test:
        qa_pairs = qa_pairs[:1]
        args.max_steps = min(args.max_steps, 2)
        logger.info("Test mode: only 1 sample, max_steps=%d", args.max_steps)

    # 输出目录
    out_dir = os.path.dirname(args.save_file) or "."
    os.makedirs(out_dir, exist_ok=True)
    log_dir = worker_log_dir or os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # （可选）把日志落盘
    agent_log_name = (
        "agent.log"
        if args.parallel_index is None or not args.parallel_total
        else f"agent_shard_{args.parallel_index}.log"
    )
    fh = logging.FileHandler(os.path.join(out_dir, agent_log_name))
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s"))
    logging.getLogger().addHandler(fh)

    # Prompt
    prompt_tmpl = graph_agent_prompt_zeroshot if args.zero_shot else graph_agent_prompt

    # Agent
    agent = GraphAgent(llm, args, prompt_tmpl)
    agent._log_dir = log_dir

    # === 注入“只读索引”检索器 ===
    if args.kg_backend != "freebase_sparql":
        assert args.index_dir and os.path.isdir(args.index_dir), (
            f"--index_dir 不存在或未提供（仅 json 后端需要）: {args.index_dir}"
        )
        from tot.agent.retriever import Retriever as IndexRetriever

        t1 = time.time()
        retriever = IndexRetriever(
            index_dir=args.index_dir,
            graph=graph,
            embed_model_name=args.embed_model_name,
            faiss_gpu=args.faiss_gpu,
            metric=args.index_metric,
        )
        logging.info("TIMER faiss.Index load: %.1fs", time.time() - t1)

        t2 = time.time()
        try:
            _ = retriever.search_and_filter("warmup", k=1)
        except Exception as e:
            logging.debug("warmup search failed: %s", e)
        logging.info("TIMER first search: %.1fs", time.time() - t2)

        if hasattr(agent, "set_retriever"):
            agent.set_retriever(retriever)
        else:
            setattr(agent, "retriever", retriever)
    else:
        logging.info("Use Freebase SPARQL backend — skip vector index.")

    # 总初始化耗时
    logging.info("TIMER total init: %.1fs", time.time() - t0)

    # Planner logger 绑定
    planner_logger = logging.getLogger("tot.planner")
    planner_logger.setLevel(logging.DEBUG)

    stats = {"score_sum": 0.0, "halted": 0}
    outputs = []

    # === 恢复模式：如果 save_file 已存在，跳过已完成的 qid ===
    done_qids, _existing_records = _load_existing(args.save_file)
    if done_qids:
        logger.info(
            "Resume mode: %d records already exist in %s; will skip them.",
            len(done_qids),
            args.save_file,
        )

    # === 读取 graph_config.py；在 Freebase 模式下允许缺省并动态合成 ===
    from types import SimpleNamespace

    cfg_path = os.path.join(args.path, "graph_config.py")
    graph_cfg = None
    if args.kg_backend == "freebase_sparql" and not os.path.isfile(cfg_path):
        # 没有静态 schema；基于 FBGraphFuncs 动态构造一个“迷你 schema”
        rm = getattr(getattr(agent, "gfunc", None), "reverse_map", {}) or {}
        # 反向关系的键天然就是“可自动反向”的候选集合
        undirected = set(rm.keys())
        # 类型词表（能拿到什么就用什么）
        type_vocab = set()
        for attr in ("type_vocab", "types", "type_vocabulary"):
            tv = getattr(agent.gfunc, attr, None) if getattr(agent, "gfunc", None) else None
            if tv:
                try:
                    type_vocab = set(tv)
                    break
                except Exception:
                    pass
        # 若仍然缺失，则尝试从 reverse_map 的结构里兜底挖掘类型信息
        if not type_vocab and isinstance(rm, dict):
            for v in rm.values():
                if isinstance(v, (tuple, list)) and len(v) >= 2:
                    s, d = v[0], v[1]
                    if isinstance(s, str):
                        type_vocab.add(s)
                    if isinstance(d, str):
                        type_vocab.add(d)
                elif isinstance(v, dict):
                    for k in ("domain", "range", "src", "dst", "source_type", "target_type"):
                        t = v.get(k)
                        if isinstance(t, str):
                            type_vocab.add(t)
        graph_cfg = SimpleNamespace(
            NODE_TYPES=type_vocab,
            TYPE_CONSTRAINTS={},             # Freebase 走“轻 schema”，不做全局类型→关系约束
            REVERSE_MAP=rm,
            UNDIRECTED_RELATIONS=undirected, # 若空，GraphAgent 内仍会在 light 模式下动态放行
            AUTO_REVERSE_SOURCE="reverse_map",
            AUTO_REVERSE_ENABLED=True,
            NODETYPE_KEYWORDS=set(),
        )
        try:
            # 让分类器知道可能的 node types（对 planner 的提示很重要）
            from tot.planner.type_classifier import set_node_types

            set_node_types(list(graph_cfg.NODE_TYPES))
        except Exception:
            pass
        logger.info(
            "Freebase dynamic schema: types=%d, reverse=%d, undirected=%d, mode=%s",
            len(graph_cfg.NODE_TYPES),
            len(graph_cfg.REVERSE_MAP),
            len(graph_cfg.UNDIRECTED_RELATIONS),
            graph_cfg.AUTO_REVERSE_SOURCE,
        )
    else:
        spec = importlib.util.spec_from_file_location("graph_config", cfg_path)
        graph_cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(graph_cfg)  # type: ignore[attr-defined]

    plan_strong_for_question: Optional[Any] = None
    inject_boot_log: Optional[Any] = None

    def _load_strong_planner():
        nonlocal plan_strong_for_question, inject_boot_log
        if plan_strong_for_question is None or inject_boot_log is None:
            from tot.planner.plan_driver_strong import (
                plan_strong_for_question as _plan_strong,
                inject_boot_log as _inject_boot,
            )

            plan_strong_for_question = _plan_strong
            inject_boot_log = _inject_boot
        return plan_strong_for_question, inject_boot_log

    tqdm_desc = "Running TOT"
    if args.parallel_index is not None and args.parallel_total:
        tqdm_desc = f"Running TOT (shard {args.parallel_index}/{args.parallel_total})"
    for idx, qa in tqdm(enumerate(qa_pairs), desc=tqdm_desc, total=len(qa_pairs)):
        qid = qa.get("qid", f"item_{idx}")
        if qid in done_qids:
            logger.info("Skip existing qid=%s", qid)
            continue
        question = qa["question"]
        gt_answer = qa["answer"]
        agent._qid = qid

        agent._hard_reset()
        # 每题清掉「已注入」标记
        if hasattr(agent, "_planner_injected"):
            delattr(agent, "_planner_injected")

        list_handler = ListHandler(agent.debug_log)
        planner_logger.addHandler(list_handler)

        # ===== Planner 阶段 =====
        if idx == 0:
            t3 = time.time()

        sparql_text = qa.get("sparql") or qa.get("SPARQL") or ""
        use_sql_candidate = (
            args.kg_backend == "freebase_sparql"
            and args.planner in {"auto", "linear-cwq"}
            and bool(sparql_text)
        )
        pipeline_output = None
        pipeline_error: Optional[Exception] = None
        bundle: Optional[Dict[str, Any]] = None
        inject_strong_fn: Optional[Any] = None

        if use_sql_candidate:
            if idx == 0:
                logging.info("planner=sql2linear_pipeline (no LLM call)")
            try:
                bundle, pipeline_output = _build_sql_linear_bundle(
                    sparql_text,
                    question=question,
                    qid=qid,
                )
            except Exception as e:
                pipeline_output = None
                pipeline_error = e
                linear_fail_policy = os.getenv("TOT_LINEAR_CWQ_FAIL_POLICY", "noplan").strip().lower()
                if args.planner == "linear-cwq":
                    if linear_fail_policy in {"skip", "0", "false", "no"}:
                        action = "skip"
                    elif linear_fail_policy in {"strong", "fallback"}:
                        action = "fallback to strong planner"
                    else:
                        action = "run without plan"
                else:
                    action = "fallback to strong planner"
                logging.warning(
                    "sql2linear pipeline failed for qid=%s; %s: %s",
                    qid,
                    action,
                    e,
                    exc_info=(args.planner != "linear-cwq"),
                )

        # linear-cwq 模式：优先 sql2linear_pipeline；失败时默认“无 plan 继续跑”（用 max_steps）。
        # 可用环境变量 TOT_LINEAR_CWQ_FAIL_POLICY 控制：
        #   - noplan (默认): 继续跑，但 plan_linear 为空
        #   - skip: 写入 skipped 结果并跳过该题
        #   - strong: 回退到 strong planner
        if pipeline_output is None and args.planner == "linear-cwq":
            reason = "missing_sparql" if not sparql_text else "sql2linear_failed"
            linear_fail_policy = os.getenv("TOT_LINEAR_CWQ_FAIL_POLICY", "noplan").strip().lower()
            if linear_fail_policy in {"skip", "0", "false", "no"}:
                logger.warning("Skip qid=%s : planner=linear-cwq and %s", qid, reason)
                stats["halted"] += 1
                err_result = {
                    "qid": qid,
                    "question": question,
                    "model_answer": None,
                    "gt_answer": gt_answer,
                    "finished": False,
                    "skipped": True,
                    "error": reason,
                    "error_detail": (str(pipeline_error) if pipeline_error else ""),
                    "gpt4_score": 0.0,
                    "rouge_l": 0.0,
                }
                outputs.append(err_result)
                stats["score_sum"] += 0.0
                try:
                    _upsert_jsonl_atomic(args.save_file, err_result)
                except Exception as e2:
                    logger.error("Upsert to %s failed for qid=%s: %s", args.save_file, qid, e2)
                try:
                    planner_logger.removeHandler(list_handler)
                except Exception:
                    pass
                continue
            if linear_fail_policy in {"strong", "fallback"}:
                # 交给后续逻辑触发 strong planner
                pass
            else:
                # 默认：无 plan 继续跑
                try:
                    bundle = bundle or {
                        "linear": [],
                        "resolved_entities": {},
                        "planner": "linear-cwq",
                        "error": reason,
                        "error_detail": (str(pipeline_error) if pipeline_error else ""),
                    }
                    pipeline_output = SimpleNamespace(
                        plan_text=f"(linear-cwq) {reason}; running without plan (max_steps={args.max_steps})",
                        L2_native_plan_text="",
                    )
                except Exception:
                    bundle = bundle or {"linear": [], "resolved_entities": {}}
                    pipeline_output = object()
                logger.warning(
                    "planner=linear-cwq: %s for qid=%s; continue with empty plan_linear",
                    reason,
                    qid,
                )

        if pipeline_output is None:
            plan_strong, inject_strong_fn = _load_strong_planner()
            bundle = plan_strong(
                question=question,
                agent=agent,         # ★ 把 GraphAgent 传入
                graph_cfg=graph_cfg,
                max_combo=args.max_combo,
                max_hops=args.max_hops,
                temperature=agent.temperature,
            )
            if idx == 0:
                logging.info("TIMER first LLM call: %.1fs", time.time() - t3)

        # 把 planner 结果喂给 agent
        assert bundle is not None, "Planner bundle should not be None at this point."
        agent.plan_linear = bundle.get("linear", [])
        agent.entity_hint = bundle.get("resolved_entities", {}) or {}

        # Strict starting-id(anchor pool) retrieve mode: if pool is empty, skip this question.
        try:
            strict_anchor = bool(getattr(agent, "retrieve_anchor_pool", False))
        except Exception:
            strict_anchor = False
        if strict_anchor:
            anchors = []
            seen = set()
            for step_obj in list(agent.plan_linear or []):
                if not isinstance(step_obj, dict):
                    continue
                if str(step_obj.get("kind") or "").lower() != "retrieve":
                    continue
                spec = step_obj.get("retrieve") or {}
                if not isinstance(spec, dict):
                    continue
                aid = spec.get("anchor_id")
                if not aid:
                    continue
                try:
                    mid = agent._normalize_mid(str(aid))
                except Exception:
                    mid = str(aid)
                if not mid or mid in seen:
                    continue
                seen.add(mid)
                anchors.append(mid)
            if not anchors:
                logger.warning("Skip qid=%s : starting-id(anchor pool) is empty", qid)
                stats["halted"] += 1
                err_result = {
                    "qid": qid,
                    "question": question,
                    "model_answer": None,
                    "gt_answer": gt_answer,
                    "finished": False,
                    "skipped": True,
                    "error": "anchor_pool_empty",
                    "gpt4_score": 0.0,
                    "rouge_l": 0.0,
                }
                outputs.append(err_result)
                stats["score_sum"] += 0.0
                try:
                    _upsert_jsonl_atomic(args.save_file, err_result)
                except Exception as e2:
                    logger.error("Upsert to %s failed for qid=%s: %s", args.save_file, qid, e2)
                continue

        # 在 driver 里已尝试注入；此处仅在尚未注入时再注入一次（去重）
        if not getattr(agent, "_planner_injected", False):
            try:
                if pipeline_output is not None:
                    _inject_sql_linear_boot_log(
                        agent=agent,
                        qid=qid,
                        question=question,
                        bundle=bundle,
                        pipeline_output=pipeline_output,
                    )
                else:
                    _, inject_fn = _load_strong_planner()
                    if inject_strong_fn is None:
                        inject_strong_fn = inject_fn
                    if inject_strong_fn is not None:
                        inject_strong_fn(
                            agent=agent,
                            qid=qid,
                            question=question,
                            bundle=bundle,
                            extra={"max_combo": args.max_combo, "max_hops": args.max_hops},
                        )
            except Exception:
                # 线性 planner 可能缺少强规划器依赖字段；忽略注入失败以保持流程
                pass
            setattr(agent, "_planner_injected", True)

        # 分隔线：切换到 Agent 执行段
        _dlog(agent, "\n---------- [SWITCH → AGENT/RUN BEGIN] ----------")

        try:
            agent.run(question, gt_answer)
        except (HTTPStatusError, BadRequestError, RuntimeError) as e:
            msg = str(e)
            if "context length" in msg or "prompt too long" in msg:
                logger.warning("Skip qid=%s : prompt too long (%s)", qid, e)
                stats["halted"] += 1
                err_result = {
                    "qid": qid, "question": question,
                    "model_answer": None, "gt_answer": gt_answer,
                    "finished": False, "error": "context_length_exceeded",
                    "gpt4_score": 0.0,
                    "rouge_l": 0.0,
                }
                outputs.append(err_result)
                stats["score_sum"] += 0.0
                # === 增量写入（异常场景也立即原子 upsert 并跳过后续流程） ===
                try:
                    _upsert_jsonl_atomic(args.save_file, err_result)
                except Exception as e2:
                    logger.error("Upsert to %s failed for qid=%s: %s", args.save_file, qid, e2)
                continue
            else:
                planner_logger.removeHandler(list_handler)
                raise
        finally:
            # 分隔线：Agent 执行段结束
            _dlog(agent, "---------- [AGENT/RUN END] ----------")
            try:
                planner_logger.removeHandler(list_handler)
            except Exception:
                pass

        # ===== 题目级显存清理（稳定长跑） =====
        try:
            import torch as _torch, gc as _gc
            flag = os.getenv("TOT_CUDA_GC", "0").lower()
            if flag == "1":
                _torch.cuda.empty_cache()
                _torch.cuda.reset_peak_memory_stats()
                _gc.collect()
            elif flag == "auto":
                if _torch.cuda.is_available():
                    alloc = _torch.cuda.memory_allocated()
                    reserv = _torch.cuda.memory_reserved()
                    frag = reserv - alloc
                    if frag > 6 * 1024**3 or (reserv > 0 and frag / reserv > 0.40):
                        _torch.cuda.empty_cache()
                        _torch.cuda.reset_peak_memory_stats()
                        _gc.collect()
        except Exception:
            pass

        # 保存链路与日志
        if not hasattr(agent, "root") or agent.root is None:
            raise RuntimeError("agent has no root node; ensure agent.run(...) sets self.root")

        chain_nodes = _trace_single_chain(agent.root)
        with open(os.path.join(log_dir, f"{qid}_chain.txt"), "w", encoding="utf-8") as fp:
            for i, nd in enumerate(chain_nodes):
                fp.write(f"----- Node {i}, depth={nd.depth}, failed={nd.failed}, finished={nd.finished}\n")
                fp.write(nd.scratchpad + "\n\n")

        if hasattr(agent, "debug_log"):
            with open(os.path.join(log_dir, f"{qid}_debug.txt"), "w", encoding="utf-8") as fp:
                for seg in agent.debug_log:
                    fp.write(seg + "\n\n")

        if hasattr(agent, "full_log"):
            with open(os.path.join(log_dir, f"{qid}_full.txt"), "w", encoding="utf-8") as fp:
                for seg in agent.full_log:
                    fp.write(seg + "\n\n")

        if hasattr(agent, "export_analysis"):
            try:
                analysis = agent.export_analysis()
            except Exception as e:
                logger.error("Export analysis failed for qid=%s: %s", qid, e)
            else:
                analysis_path = os.path.join(log_dir, f"{qid}_analysis.json")
                try:
                    with open(analysis_path, "w", encoding="utf-8") as fp:
                        json.dump(analysis, fp, ensure_ascii=False, indent=2)
                except Exception as e:
                    logger.error("Write analysis log failed for qid=%s: %s", qid, e)
                text_report_path = os.path.join(log_dir, f"{qid}_analysis.txt")
                analytics_obj = getattr(agent, "analytics", None)
                if analytics_obj:
                    try:
                        readable_report = analytics_obj.render_text(question=question)
                        with open(text_report_path, "w", encoding="utf-8") as fp:
                            fp.write(readable_report)
                    except Exception as e:
                        logger.error("Write analysis text failed for qid=%s: %s", qid, e)
                    # Structured trace for offline SFT/DPO synthesis (full prompts + full observations).
                    if hasattr(analytics_obj, "export_trace"):
                        trace_path = os.path.join(log_dir, f"{qid}_trace.json")
                        try:
                            trace = analytics_obj.export_trace()
                            with open(trace_path, "w", encoding="utf-8") as fp:
                                json.dump(trace, fp, ensure_ascii=False)
                        except Exception as e:
                            logger.error("Write trace failed for qid=%s: %s", qid, e)

        finished = agent.is_finished()
        if not finished:
            stats["halted"] += 1

        # 约束：未 Finish 的样本一律记 0 分，避免 “空答案但判对” 污染统计
        gpt4s_raw = agent.get_score()
        gpt4s = gpt4s_raw if finished else 0.0
        stats["score_sum"] += gpt4s
        ref_answer = gt_answer  # 可能是 str 或 list[str]
        model_answer = agent.answer
        steps_used = getattr(agent, "total_steps", None)
        steps_total = getattr(agent, "max_steps", None)
        steps_progress = (
            f"{steps_used}/{steps_total}" if steps_used is not None and steps_total is not None else None
        )
        is_fallback = bool(getattr(agent, "final_guess_used", False))

        def _best_rouge(refs, pred):
            if isinstance(refs, (list, tuple, set)):
                return max((rouge_l_f1(r, pred) for r in refs), default=0.0)
            return rouge_l_f1(refs, pred)

        try:
            rouge = _best_rouge(ref_answer, model_answer)
        except Exception as e:
            logger.error(f"QID={qid}: Rouge-L failed: {e}")
            rouge = 0.0

        result = {
            "qid": qid,
            "question": question,
            "model_answer": agent.answer,
            "gt_answer": gt_answer,
            "finished": finished,
            "steps_used": steps_used,
            "max_steps": steps_total,
            "steps_progress": steps_progress,
            "is_fallback": is_fallback,
            "gpt4_score": gpt4s,
            "rouge_l": rouge,
        }
        outputs.append(result)

        # === 增量写入：每题完成即原子 upsert（qid 去重） ===
        try:
            _upsert_jsonl_atomic(args.save_file, result)
        except Exception as e:
            logger.error("Upsert to %s failed for qid=%s: %s", args.save_file, qid, e)

    # 不再在末尾整体覆盖写文件；结果已在循环中逐条落盘

    N = len(outputs)
    if args.parallel_index is not None and args.parallel_total:
        print(f"===== Statistics (shard {args.parallel_index}/{args.parallel_total}) =====")
    else:
        print("===== Statistics =====")
    print(f"Samples: {N}   halted: {stats['halted']}")
    avg_gpt4 = sum(o["gpt4_score"] for o in outputs)/N if N else 0.0
    avg_rl   = sum(o["rouge_l"] for o in outputs)/N if N else 0.0
    hit_gpt4 = sum(int(o["gpt4_score"]>=0.5) for o in outputs)/N if N else 0.0
    hit_rl   = sum(int(o["rouge_l"]>=0.5) for o in outputs)/N if N else 0.0
    print(f"GPT-4 semantic score: avg={avg_gpt4:.4f}  accuracy(≥0.5)={hit_gpt4:.3%}")
    print(f"Rouge-L F1:           avg={avg_rl:.4f}     accuracy(≥0.5)={hit_rl:.3%}")


if __name__ == "__main__":
    main()
