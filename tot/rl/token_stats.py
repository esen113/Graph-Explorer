# -*- coding: utf-8 -*-
"""
Phase 2: token-level stats for ToT Phase-1 samples (no training).
Compute per-response-token:
  - old_logp  : log prob under current policy
  - ref_logp  : log prob under frozen reference model
  - value     : scalar value from the value head (if present)

Inputs:
  - A batch dict with right-padded tensors:
      input_ids      : [B, L]
      attention_mask : [B, L]   (0/1)
      response_mask  : [B, L]   (0/1; marks "newly generated" segment)
      lens           : Optional[List[int]] each response length. If omitted, will be computed from response_mask.

Conventions:
  - Next-token prediction: align logits[:, :-1, :] with targets=input_ids[:, 1:].
  - Mask is also shifted: resp_mask = response_mask[:, 1:].
  - Only positions with resp_mask==1 are kept and flattened to 1D.

This module does NOT depend on any trainer/engine. It only needs:
  - torch
  - transformers
  - tot.rl.buffer.Experience (for collate utilities if you batch from Experience list)

Author: Phase-2 minimal, faithful implementation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .buffer import Experience


# ------------------------------- Collate -------------------------------

def collate_experiences(
    exps: List[Experience],
    pad_id: int,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """
    Right-pad a list of Experience into a batch dict suitable for compute_old().

    Args:
      exps   : list of Experience (each with 1D tensors: input_ids, attention_mask, response_mask)
      pad_id : pad token id to use for input_ids padding (attention/response masks will pad with 0)
      device : torch.device to place tensors on (defaults to policy device later if None)

    Returns:
      {
        "input_ids":       LongTensor [B, Lmax],
        "attention_mask":  LongTensor [B, Lmax] (0/1),
        "response_mask":   LongTensor [B, Lmax] (0/1),
        "lens":            LongTensor [B]       (response lengths),
        "thought_mask":    LongTensor [B, Lmax] (0/1, optional),
        "action_mask":     LongTensor [B, Lmax] (0/1, optional),
        "reflection_mask": LongTensor [B, Lmax] (0/1, optional),
      }
    """
    if not exps:
        raise ValueError("collate_experiences: empty exps.")

    B = len(exps)
    Lmax = max(int(e.input_ids.numel()) for e in exps)

    # Allocate
    input_ids      = torch.full((B, Lmax), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((B, Lmax), dtype=torch.long)
    response_mask  = torch.zeros((B, Lmax), dtype=torch.long)
    lens           = torch.zeros((B,), dtype=torch.long)

    # Optional phase masks
    thought_mask    = torch.zeros((B, Lmax), dtype=torch.long)
    action_mask     = torch.zeros((B, Lmax), dtype=torch.long)
    reflection_mask = torch.zeros((B, Lmax), dtype=torch.long)

    # Copy per row
    for i, e in enumerate(exps):
        L = int(e.input_ids.numel())
        input_ids[i, :L]      = e.input_ids.long()
        attention_mask[i, :L] = e.attention_mask.long()
        response_mask[i, :L]  = e.response_mask.long()
        lens[i]               = int(e.resp_len)

        # Optional masks: if provided on Experience, copy; else default to 0
        if hasattr(e, "thought_mask") and getattr(e, "thought_mask") is not None:
            tl = int(e.thought_mask.numel())
            thought_mask[i, :tl] = e.thought_mask.long()
        if hasattr(e, "action_mask") and getattr(e, "action_mask") is not None:
            al = int(e.action_mask.numel())
            action_mask[i, :al] = e.action_mask.long()
        if hasattr(e, "reflection_mask") and getattr(e, "reflection_mask") is not None:
            rl = int(e.reflection_mask.numel())
            reflection_mask[i, :rl] = e.reflection_mask.long()

        # Fallback: if no action_mask but response tokens exist, treat response as action
        if action_mask[i].sum().item() == 0 and response_mask[i].sum().item() > 0:
            action_mask[i, :L] = response_mask[i, :L]

    if device is not None:
        input_ids       = input_ids.to(device)
        attention_mask  = attention_mask.to(device)
        response_mask   = response_mask.to(device)
        lens            = lens.to(device)
        thought_mask    = thought_mask.to(device)
        action_mask     = action_mask.to(device)
        reflection_mask = reflection_mask.to(device)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "lens": lens,
        "thought_mask": thought_mask,
        "action_mask": action_mask,
        "reflection_mask": reflection_mask,
    }


# ------------------------------ Compute -------------------------------

def _base_model(m):
    """Return the underlying CausalLM backbone if model is a TRL wrapper; else itself."""
    return getattr(m, "pretrained_model", m)


def _has_v_head(m) -> bool:
    """Best-effort check for TRL value head."""
    return hasattr(m, "v_head") and getattr(m, "v_head") is not None


@torch.no_grad()
def compute_old(
    policy,  # AutoModelForCausalLMWithValueHead or TRL wrapper (must expose .v_head for values)
    ref,     # Frozen reference model (same arch as policy; logits-only is fine)
    batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor | List[int] | float]:
    """
    Compute token-level {old_logp, ref_logp, value} for response tokens only.

    Required keys in `batch`:
      input_ids:      [B, L] long
      attention_mask: [B, L] long
      response_mask:  [B, L] long
      lens:           [B]    long (optional; inferred from response_mask if missing)

    Returns a dict:
      {
        "flat_old_logp": FloatTensor [sum(lens)],
        "flat_ref_logp": FloatTensor [sum(lens)],
        "flat_value":    FloatTensor [sum(lens)] or None if v_head missing,
        "lens":          List[int],            # per-sample response length
        "kl_mean":       float,                # mean(old - ref) over response tokens
        "kl_abs_mean":   float,                # mean(abs(old - ref)) over response tokens
      }
    """
    if not {"input_ids", "attention_mask", "response_mask"}.issubset(batch.keys()):
        raise KeyError("compute_old: batch must contain input_ids, attention_mask, response_mask.")

    input_ids      = batch["input_ids"].long()
    attention_mask = batch["attention_mask"].long()
    response_mask  = batch["response_mask"].long()
    lens_tensor    = batch.get("lens", response_mask.sum(dim=1).long())

    # Resolve device: use policy's first param device
    device = next(policy.parameters()).device
    input_ids      = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    response_mask  = response_mask.to(device)
    lens_tensor    = lens_tensor.to(device)

    # ---- Forward policy ----
    policy.eval()
    base_p = _base_model(policy)
    out_p = base_p(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    logits_p = out_p.logits                  # [B, L, V]
    hidden_p = out_p.hidden_states[-1]       # [B, L, H]

    # Align for next-token prediction
    targets = input_ids[:, 1:]               # [B, L-1]
    logits_p = logits_p[:, :-1, :]           # [B, L-1, V]
    mask = response_mask[:, 1:]              # [B, L-1]

    # ★ Memory-safe log p(y|x): logit(target) − logsumexp(logits)
    #   避免 materialize 全词表的 log_softmax([B,L-1,V]) 巨张量
    tgt_logits_p = logits_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
    lse_p = torch.logsumexp(logits_p, dim=-1)                               # [B, L-1]
    logp_p = (tgt_logits_p - lse_p)                                         # [B, L-1]

    # Value head (if present on the wrapper)
    values = None
    if _has_v_head(policy):
        # hidden alignment: use hidden[:, :-1, :]
        values = policy.v_head(hidden_p[:, :-1, :]).squeeze(-1)  # [B, L-1]
        # be explicit on dtype to avoid unexpected bf16/half mismatch
        values = values.float()

    # ---- Forward reference (frozen) ----
    ref.eval()
    base_r = _base_model(ref)
    out_r = base_r(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=False,
        use_cache=False,
    )
    logits_r = out_r.logits[:, :-1, :]       # [B, L-1, V]
    # ★ 同上：仅按目标词取值并做 LSE 规约
    tgt_logits_r = logits_r.gather(-1, targets.unsqueeze(-1)).squeeze(-1)   # [B, L-1]
    lse_r = torch.logsumexp(logits_r, dim=-1)                                # [B, L-1]
    logp_r = (tgt_logits_r - lse_r)                                          # [B, L-1]

    # ---- Keep only response tokens ----
    m = mask.bool()                          # [B, L-1]
    flat_old = logp_p[m]                     # [sum(lens)]
    flat_ref = logp_r[m]                     # [sum(lens)]
    flat_val = (values[m] if values is not None else None)

    # ---- Build outputs ----
    lens: List[int] = lens_tensor.tolist()
    # Sanity: ensure sum(lens) equals numel of flat_old/flat_ref
    if flat_old.numel() != int(torch.as_tensor(lens).sum()):
        # As a safety, recompute lens from mask to avoid any upstream mismatch.
        lens = mask.sum(dim=1).tolist()

    kl = (flat_old - flat_ref)
    kl_mean = kl.mean().item() if kl.numel() > 0 else 0.0
    kl_abs_mean = kl.abs().mean().item() if kl.numel() > 0 else 0.0

    return {
        "flat_old_logp": flat_old.detach(),
        "flat_ref_logp": flat_ref.detach(),
        "flat_value": None if flat_val is None else flat_val.detach(),
        "lens": lens,
        "kl_mean": kl_mean,
        "kl_abs_mean": kl_abs_mean,  # helpful for diagnostics
    }


__all__ = [
    "collate_experiences",
    "compute_old",
]
