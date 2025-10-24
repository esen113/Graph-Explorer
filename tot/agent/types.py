from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class StepOutcome:
    prompt: str
    phase_before: str
    phase_after: str
    observation: str
    err_code: Optional[str]
    progress: bool
    done: bool
    answer: str
    stage_idx_before: Optional[int]
    stage_idx_after: Optional[int]
    branch_idx: Optional[int]
    budget_current: Optional[int]
    info: Dict[str, Any]

