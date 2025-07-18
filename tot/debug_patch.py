"""Runtime patch to dump branch prompts and probe traces when ``TOT_BRANCH_DEBUG`` is set.

Make sure to import this module *before* importing :mod:`tot` so that the
wrappers install correctly."""

import os
import json
import uuid
from functools import wraps
from collections import defaultdict

# ---------------- 1. 公用变量 ----------------
_RUN_ID   = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
_COUNTER  = 0
_PROBE_BUF: dict[int, list[str]] = defaultdict(list)


def _record(stage, msg: str) -> None:
    """收集 probe 日志，稍后一起写入文件。"""
    _PROBE_BUF[id(stage)].append(msg)


# ---------------- 2. prompt-dump ----------------
def _dump(stage_mgr, stage, prompt, note: str) -> None:
    """把当前分支 prompt 及 probe_trace 落地到 logs/ 下的 JSON。"""
    if getattr(stage, "_prompt_dumped", False):
        return
    stage._prompt_dumped = True

    # ① 确定日志目录
    stage_mgr = stage_mgr or getattr(stage, "_manager", None)
    log_dir   = getattr(getattr(stage_mgr, "agent", None), "_log_dir", "./logs")
    os.makedirs(log_dir, exist_ok=True)

    # ② 生成文件名
    global _COUNTER
    _COUNTER += 1
    fname = f"branch_prompt_{_RUN_ID}_stage{stage.k}_{_COUNTER:04d}.json"
    path  = os.path.join(log_dir, fname)

    # ③ 收集主链栈信息
    stack_info = [
        {
            "stage":     st.k,
            "milestone": st.milestone,
            "hint":      st.stage_hint,
            "branch_idx": st.branch_idx,
        }
        for st in getattr(stage_mgr, "stack", [])
    ]

    # ④ 打包 payload
    payload = {
        "note":            note,
        "node_id":         id(stage),
        "stage":           stage.k,
        "milestone":       stage.milestone,
        "static_backbone": stage.static_backbone,
        "dynamic_log":     stage.dynamic_log,
        "stage_hint":      stage.stage_hint,
        "past_fail_specs": list(getattr(stage, "past_fail_specs", [])),
        "preferred_rels":  getattr(stage, "preferred_rels", []),
        "graph_def":       getattr(getattr(stage_mgr, "agent", None), "graph_def", ""),
        "stage_stack":     stack_info,
        "final_prompt_len": len(prompt),
        "final_prompt":     prompt[:50_000] + ("...<truncated>" if len(prompt) > 50_000 else ""),
        "probe_trace":     _PROBE_BUF.pop(id(stage), []),
    }

    # ⑤ 落地
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[branch-debug] prompt dump ▶ {path}")


# ---------------- 3. 打补丁 ----------------
def _install_prompt_dump():
    """替换 build_branch_gen_prompt / _spawn_branches，负责 dump prompt。"""
    from tot.agent.stage_manager import StageManager
    from tot.utils.utils_branch import build_branch_gen_prompt as _orig_build
    import tot.utils.utils_branch as _bmod

    if getattr(_bmod, "_PATCHED_PROMPT_DUMP", False):
        return
    _bmod._PATCHED_PROMPT_DUMP = True

    # 3.1 build_branch_gen_prompt
    @wraps(_orig_build)
    def _wrap_build(agent, stage, *a, **kw):
        prompt = _orig_build(agent, stage, *a, **kw)
        if os.getenv("TOT_BRANCH_DEBUG"):
            # Stage 不一定带 _manager，用 getattr 兜底
            _dump(getattr(stage, "manager", None), stage, prompt, note="via build()")
        return prompt
    _bmod.build_branch_gen_prompt = _wrap_build

    # 3.2 StageManager._spawn_branches
    orig_spawn = StageManager._spawn_branches
    @wraps(orig_spawn)
    def _wrap_spawn(self, stage, *a, **kw):
        if os.getenv("TOT_BRANCH_DEBUG"):
            prompt = _wrap_build(self.agent, stage)  # 用 wrap 后的 build，可确保 probe 已收集
            _dump(self, stage, prompt, note="via spawn()")
        return orig_spawn(self, stage, *a, **kw)
    StageManager._spawn_branches = _wrap_spawn


# ---------------- 4. probe wrappers ----------------
def _install_call_order_probe():
    """spawn / stage 进入顺序"""
    from tot.agent.stage_manager import StageManager

    # spawn
    orig_spawn = StageManager._spawn_branches
    @wraps(orig_spawn)
    def _wrap_spawn(self, stage, *a, **kw):
        _record(stage, f"[probe][spawn ] try stage{stage.k} backbone_len={len(stage.static_backbone)}")
        return orig_spawn(self, stage, *a, **kw)
    StageManager._spawn_branches = _wrap_spawn

    # start_stage
    orig_start = StageManager.start_stage
    @wraps(orig_start)
    def _wrap_start(self, ventry, milestone=None, *a, **kw):
        cur_stage = self.stack[-1] if self.stack else ventry
        _record(cur_stage, f"[probe][stage ] >>> enter stage{len(self.stack)} (milestone={milestone})")
        return orig_start(self, ventry, milestone=milestone, *a, **kw)
    StageManager.start_stage = _wrap_start


def _install_refresh_probe():
    from tot.agent.stage_manager import StageManager
    orig_refresh = StageManager._refresh_backbone
    @wraps(orig_refresh)
    def _wrap_refresh(self, stage, *a, **kw):
        _record(stage, f"[probe][refresh] stage{stage.k} delta_len={len(getattr(stage,'delta',''))}"
                      f" back_before={len(stage.static_backbone)}")
        res = orig_refresh(self, stage, *a, **kw)
        _record(stage, f"[probe][refresh] stage{stage.k} back_after={len(stage.static_backbone)}")
        return res
    StageManager._refresh_backbone = _wrap_refresh


def _install_delta_probe():
    from tot.agent.GraphAgent import GraphAgent
    orig_swap = GraphAgent._swap_branch
    @wraps(orig_swap)
    def _wrap_swap(self, stage, old, new):
        _record(stage, f"[probe][delta  ] stage{stage.k} len(delta)={len(getattr(new,'delta',''))}")
        return orig_swap(self, stage, old, new)
    GraphAgent._swap_branch = _wrap_swap


def _install_debug_probes():
    _install_delta_probe()
    _install_refresh_probe()
    _install_call_order_probe()


# ---------------- 5. 入口 ----------------
if os.getenv("TOT_BRANCH_DEBUG"):
    try:
        _install_prompt_dump()   # 先装 dump
        _install_debug_probes()  # 再装 probe
    except Exception as e:
        print("[branch-debug] patch failed:", e)
