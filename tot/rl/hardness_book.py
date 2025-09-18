# -*- coding: utf-8 -*-
"""Lightweight per-question hardness tracker and sampler for dynamic difficulty."""
from __future__ import annotations

import json
import os
import random
import hashlib
from collections import deque
from typing import Any, Dict, List, Optional, Tuple


def _qid_of(qa: Dict[str, str]) -> str:
    qid = qa.get("id") or qa.get("qid")
    if qid:
        return str(qid)
    raw = (qa.get("question", "") + "\n" + qa.get("answer", "")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


class HardnessBook:
    """Maintain a sliding window of recent episode outcomes per question."""

    def __init__(
        self,
        path: str,
        K: int = 64,
        eps: float = 0.02,
        steps_ref: int = 8,
        errs_ref: int = 2,
        tokens_ref: int = 512,
        w_s: float = 0.2,
        w_e: float = 0.1,
        w_t: float = 0.0,
        cold_bonus: float = 0.5,
        recency_R: int = 10,
    ) -> None:
        self.path = path
        self.K = int(K)
        self.eps = float(eps)
        self.steps_ref = float(max(1, steps_ref))
        self.errs_ref = float(max(1, errs_ref))
        self.tokens_ref = float(max(1, tokens_ref))
        self.w_s = float(w_s)
        self.w_e = float(w_e)
        self.w_t = float(w_t)
        self.cold_bonus = float(cold_bonus)
        self.recency_R = int(max(1, recency_R))
        self.clock = 0
        self.items: Dict[str, Dict[str, Any]] = {}

        if os.path.isfile(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.K = int(raw.get("K", self.K))
                self.eps = float(raw.get("eps", self.eps))
                self.clock = int(raw.get("clock", 0))
                for qid, rec in (raw.get("items", {}) or {}).items():
                    dq = deque(maxlen=self.K)
                    for ev in rec.get("hist", []):
                        dq.append((int(ev.get("p", 0)), int(ev.get("s", 0)), int(ev.get("e", 0)), int(ev.get("t", 0))))
                    self.items[str(qid)] = {
                        "hist": dq,
                        "last_seen": int(rec.get("last_seen", -10)),
                    }
            except Exception:
                pass

    def _ensure_qid(self, qid: str) -> None:
        if qid not in self.items:
            self.items[qid] = {"hist": deque(maxlen=self.K), "last_seen": -10}

    def record_episode(self, qid: str, passed: bool, steps: int, errs: int, tokens: int) -> None:
        self._ensure_qid(qid)
        self.items[qid]["hist"].append((1 if passed else 0, int(steps), int(errs), int(tokens)))
        self.items[qid]["last_seen"] = int(self.clock)
        self.clock += 1

    def stats(self, qid: str) -> Dict[str, float]:
        self._ensure_qid(qid)
        hist = self.items[qid]["hist"]
        if not hist:
            return {
                "pass_rate": 0.0,
                "avg_steps": 1.0,
                "avg_errs": 1.0,
                "avg_tokens": 1.0,
            }
        n = float(len(hist))
        s_pass = sum(p for (p, _, _, _) in hist)
        s_steps = sum(s for (_, s, _, _) in hist)
        s_errs = sum(e for (_, _, e, _) in hist)
        s_tokens = sum(t for (_, _, _, t) in hist)
        return {
            "pass_rate": s_pass / n,
            "avg_steps": s_steps / n,
            "avg_errs": s_errs / n,
            "avg_tokens": s_tokens / n,
        }

    def hardness(self, qid: str, now_iter: Optional[int] = None) -> float:
        self._ensure_qid(qid)
        st = self.stats(qid)
        pass_rate = st["pass_rate"]
        s_norm = st["avg_steps"] / self.steps_ref
        e_norm = st["avg_errs"] / self.errs_ref
        t_norm = st["avg_tokens"] / self.tokens_ref
        core = (1.0 - pass_rate) * (1.0 + self.w_s * s_norm + self.w_e * e_norm + self.w_t * t_norm)
        if len(self.items[qid]["hist"]) == 0:
            core += self.cold_bonus
        last = int(self.items[qid].get("last_seen", -10))
        cur = int(self.clock if now_iter is None else now_iter)
        gap = max(0, cur - last)
        recency_boost = min(1.0, gap / float(self.recency_R))
        return max(0.0, core) * (1.0 + recency_boost)

    def weights(self, qids: List[str], now_iter: Optional[int] = None) -> List[float]:
        return [self.eps + self.hardness(qid, now_iter=now_iter) for qid in qids]

    def save(self) -> None:
        directory = os.path.dirname(self.path) or "."
        os.makedirs(directory, exist_ok=True)
        payload = {
            "K": self.K,
            "eps": self.eps,
            "clock": self.clock,
            "items": {
                qid: {
                    "last_seen": rec.get("last_seen", -10),
                    "hist": [
                        {"p": p, "s": s, "e": e, "t": t}
                        for (p, s, e, t) in list(rec.get("hist", []))
                    ],
                }
                for qid, rec in self.items.items()
            },
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


class WeightedPlanner:
    """Sample questions without replacement according to hardness weights."""

    def __init__(
        self,
        dataset: List[Dict[str, str]],
        book: HardnessBook,
        seed: Optional[int] = None,
    ) -> None:
        self.dataset = dataset
        self.book = book
        self.queue: List[str] = []
        self.qid2qa = { _qid_of(qa): qa for qa in dataset }
        self._rng = random.Random(seed)

    def plan(self, steps: int, now_iter: Optional[int] = None) -> None:
        qids = list(self.qid2qa.keys())
        if not qids:
            self.queue = []
            return
        weights = self.book.weights(qids, now_iter=now_iter)
        candidates = list(zip(qids, weights))
        total = sum(w for _, w in candidates)
        chosen: List[str] = []
        for _ in range(min(max(0, int(steps)), len(candidates))):
            if total <= 0:
                pick_qid = self._rng.choice([qid for qid, _ in candidates])
            else:
                r = self._rng.random() * total
                acc = 0.0
                pick_idx = 0
                for idx, (_, w_i) in enumerate(candidates):
                    acc += w_i
                    if acc >= r:
                        pick_idx = idx
                        break
                pick_qid = candidates[pick_idx][0]
            chosen.append(pick_qid)
            total -= candidates[pick_idx][1]
            candidates.pop(pick_idx)
        self.queue = chosen

    def next_qa(self) -> Tuple[str, str, str]:
        if not self.queue:
            if not self.qid2qa:
                return "", "", ""
            qid = self._rng.choice(list(self.qid2qa.keys()))
        else:
            qid = self.queue.pop(0)
        qa = self.qid2qa[qid]
        return qa.get("question", ""), qa.get("answer", ""), qid
