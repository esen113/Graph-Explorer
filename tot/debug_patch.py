"""Runtime patch to dump branch generation prompts when debugging."""
import os
import json
import datetime
import uuid
from functools import wraps

_RUN_ID = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
_COUNTER = 0


def _now():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def _dump(stage_mgr, stage, prompt, extra_note=""):
    """Dump prompt details to a JSON file if not already dumped."""
    if getattr(stage, "_prompt_dumped", False):
        return
    setattr(stage, "_prompt_dumped", True)

    stage_mgr = stage_mgr or getattr(stage, "_manager", None) or getattr(stage, "manager", None)
    log_dir = getattr(getattr(stage_mgr, "agent", None), "_log_dir", "./logs")
    os.makedirs(log_dir, exist_ok=True)
    global _COUNTER
    _COUNTER += 1
    fname = f"branch_prompt_{_RUN_ID}_stage{stage.k}_{_COUNTER:04d}.json"
    path = os.path.join(log_dir, fname)

    stack_info = []
    if stage_mgr:
        for st in getattr(stage_mgr, "stack", []):
            stack_info.append(
                {
                    "stage": st.k,
                    "milestone": st.milestone,
                    "hint": st.stage_hint,
                    "branch_idx": st.branch_idx,
                }
            )

    payload = {
        "note": extra_note,
        "node_id": id(stage),
        "stage": stage.k,
        "milestone": stage.milestone,
        "static_backbone": stage.static_backbone,
        "dynamic_log": stage.dynamic_log,
        "stage_hint": stage.stage_hint,
        "past_fail_specs": list(getattr(stage, "past_fail_specs", [])),
        "preferred_rels": getattr(stage, "preferred_rels", []),
        "graph_def": getattr(getattr(stage_mgr, "agent", None), "graph_def", ""),
        "stage_stack": stack_info,
        "final_prompt_len": len(prompt),
        "final_prompt": prompt[:50000] + ("...<truncated>" if len(prompt) > 50000 else ""),
    }

    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[branch-debug] prompt dump @ {path}")
    except Exception as e:  # pragma: no cover - ignore
        print("[branch-debug] dump fail:", e)


def _install():
    from tot.agent.stage_manager import StageManager
    from tot.utils.utils_branch import build_branch_gen_prompt as _orig_build

    import tot.utils.utils_branch as _bmod

    if getattr(_bmod, "_PATCHED_PROMPT_DUMP", False):
        return
    _bmod._PATCHED_PROMPT_DUMP = True

    @wraps(_orig_build)
    def _wrap_build(stage, *args, **kwargs):
        prompt = _orig_build(stage, *args, **kwargs)
        if os.getenv("TOT_BRANCH_DEBUG"):
            _dump(stage._manager, stage, prompt, extra_note="via build()")
        return prompt

    _bmod.build_branch_gen_prompt = _wrap_build

    orig_spawn = StageManager._spawn_branches

    @wraps(orig_spawn)
    def _wrap_spawn(self, stage, *args, **kwargs):
        if os.getenv("TOT_BRANCH_DEBUG"):
            prompt = _orig_build(stage, *args, **kwargs)
            _dump(self, stage, prompt, extra_note="via spawn()")
        return orig_spawn(self, stage, *args, **kwargs)

    StageManager._spawn_branches = _wrap_spawn


if os.getenv("TOT_BRANCH_DEBUG"):
    try:
        _install()
    except Exception as e:  # pragma: no cover - safeguard
        print("[branch-debug] patch failed:", e)

# -------- extra verbose patch --------
def _install_verbose():
    from tot.agent.stage_manager import StageManager

    # a. 在 _refresh_backbone 里打印写入长度
    orig_refresh = StageManager._refresh_backbone

    def _wrap_refresh(self, stage, *a, **kw):
        before = len(stage.static_backbone)
        print(
            f"[refresh] stage{stage.k} before={before} "
            f"delta={len(getattr(stage, 'delta', ''))}"
        )
        res = orig_refresh(self, stage, *a, **kw)
        after = len(stage.static_backbone)
        print(f"[refresh] stage{stage.k} after ={after}")
        return res

    StageManager._refresh_backbone = _wrap_refresh

    # b. 在 start_stage 打印切换及里程碑
    orig_start = StageManager.start_stage

    def _wrap_start(self, ventry, milestone=None, *a, **kw):
        print(f"[stage] >>> enter stage{len(self.stack)} (milestone={milestone})")
        return orig_start(self, ventry, milestone=milestone, *a, **kw)

    StageManager.start_stage = _wrap_start

    # c. 在 _spawn_branches 打印触发时机
    orig_spawn = StageManager._spawn_branches

    def _wrap_spawn(self, stage, *a, **kw):
        print(f"[spawn ] try stage{stage.k} backbone_len={len(stage.static_backbone)}")
        return orig_spawn(self, stage, *a, **kw)

    StageManager._spawn_branches = _wrap_spawn

# _install_verbose()

# -------- call order probe patch --------
def _install_call_order_probe():
    """Print call order for key StageManager methods."""
    from tot.agent.stage_manager import StageManager

    # ---------- _refresh_backbone ----------
    orig_refresh = StageManager._refresh_backbone

    def _wrap_refresh(self, stage, *a, **kw):
        print(
            f"[probe][refresh] stage{stage.k} delta_len={len(getattr(stage, 'delta', ''))}"
            f"  back_before={len(stage.static_backbone)}"
        )
        res = orig_refresh(self, stage, *a, **kw)
        print(f"[probe][refresh] stage{stage.k} back_after={len(stage.static_backbone)}")
        return res

    StageManager._refresh_backbone = _wrap_refresh

    # ---------- _spawn_branches ----------
    orig_spawn = StageManager._spawn_branches

    def _wrap_spawn(self, stage, *a, **kw):
        print(
            f"[probe][spawn ] try stage{stage.k}  backbone_len={len(stage.static_backbone)}"
        )
        return orig_spawn(self, stage, *a, **kw)

    StageManager._spawn_branches = _wrap_spawn

    # ---------- start_stage ----------
    orig_start = StageManager.start_stage

    def _wrap_start(self, ventry, milestone=None, *a, **kw):
        print(f"[probe][stage ] >>> enter stage{len(self.stack)} (milestone={milestone})")
        return orig_start(self, ventry, milestone=milestone, *a, **kw)

    StageManager.start_stage = _wrap_start


_install_call_order_probe()

